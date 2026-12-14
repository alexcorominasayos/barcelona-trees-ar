# Barcelona Trees AR

*Leer en español: [README.es.md](README.es.md)*

Point a camera at the leaves of a Barcelona street tree and find out which species it is, shown as a 3D label in augmented reality.

![The label follows a photo of a holm oak in front of the webcam](docs/unity_ar_demo.gif)

This repository holds the whole project: the data and the image classification models, the API that serves them, and the Unity app that shows the answer in augmented reality. It is a university project for the RAIA course (Augmented Reality + Artificial Intelligence).

## How it works

```
Unity AR app ──photo (JPEG)──▶ FastAPI  POST /process ──▶ CNN model
     ▲                                                       │
     └──── JSON: species, common names, confidence ◀─────────┘
```

A [Streamlit](https://streamlit.io/) panel does the same from a browser, so anyone can test the model without Unity. See [Try the model](#try-the-model) and [The Unity app](#the-unity-app).

If the client also sends its location, the API combines the photo with the trees of Barcelona's inventory around it: see [Adding the location](#adding-the-location).

## Progress

- [x] Choose the species from the Barcelona tree inventory
- [x] Collect and clean the training photos
- [x] Split them into train, validation and test sets
- [x] Classical baseline: colour and texture features + SVM
- [x] Transfer learning with a pretrained CNN (Keras)
- [x] Fine-tuning
- [x] Nearly triple the training photos with a second download
- [x] FastAPI server
- [x] Streamlit test panel
- [x] Publish the trained model as a GitHub release
- [x] Unity app: a virtual plaza to test it in the classroom
- [x] Augmented reality with Vuforia and the webcam
- [x] Combine the photo with the trees around the user (location)
- [x] Test panel: history saved between sessions and a rule-based chatbot

## Data

### Which species?

The Barcelona tree inventory from [Open Data BCN](https://opendata-ajuntament.barcelona.cat/) lists **222,975 trees**. Leaving palms aside, the **15 most common species cover 70% of the trees**, so the model starts with those 15.

![Top 15 species in Barcelona](docs/top_species.png)

![Share of trees covered by the most common species](docs/species_coverage.png)

### Photos

- **Source:** research-grade photos from [iNaturalist](https://www.inaturalist.org/), only with open licences and only one photo per observation, so that several near-identical shots of the same tree do not end up split between training and test. They were downloaded in two rounds:
  1. **4,500 photos**, 300 per species, with [`src/download_inaturalist.py`](src/download_inaturalist.py).
  2. **7,488 more**, up to 500 per species, with [`src/download_more_inaturalist.py`](src/download_more_inaturalist.py), which skips every observation of the first round so that no photo is repeated. *Styphnolobium japonicum* only had 488 more.
- **Manual cleaning:** photos where the tree cannot be identified were removed: distant landscapes, overexposed shots and photos with the species name written on them (the model could learn to read the text instead of looking at the leaves). Fruits, flowers and bark were kept, because the app has to recognise them too.
- **Checks in code:** no broken files. Photos smaller than 224 px and 3 photos with a transparency layer were left out, giving **10,836 photos** in total.
- **Split:** the first round was split 70 / 15 / 15, stratified and with a fixed random seed, so each set keeps the same proportion of every species. The second round was added **only to training and validation**, so the **test set is still the same 620 photos** and every model in the results table sits exactly the same exam. In total: **8,412 train, 1,804 validation and 620 test**. The exact split, and the download each photo comes from, is saved in [`data/processed/splits.csv`](data/processed/splits.csv).

![Photos per species kept from the first download](docs/photos_per_species.png)

*Pinus pinea* lost the most photos in both rounds (many are distant shots of pine forests), so it ends with the fewest: 480, against 670 to 780 for the other species. Class weights compensate for it during training.

The photos themselves are not stored in this repository. [`data/README.md`](data/README.md) explains how to download all the data.

## Results

All models are compared on the same 620 test photos, which are used only once per model.

| Model | Training photos | Test top-1 | Test top-3 |
| --- | --- | --- | --- |
| Random guess | – | 6.7% | 20.0% |
| SVM on colour and texture features | 2,891 | 26.9% | 54.8% |
| MobileNetV2, frozen (transfer learning) | 2,891 | 55.2% | 79.0% |
| MobileNetV2, fine-tuned | 2,891 | 63.4% | 85.2% |
| MobileNetV2, frozen (transfer learning) | 8,412 | 54.8% | 78.5% |
| MobileNetV2, fine-tuned | 8,412 | **69.4%** | **90.8%** |

*Top-3: the right species is among the model's three most likely answers.*

### Classical baseline

An SVM with an RBF kernel (C = 10, chosen on the validation set, and balanced class weights) on an HSV colour histogram and LBP texture features, trained on the first 2,891 photos.

**What the classical baseline shows.** On the validation set, colour alone reaches 23.2% and texture alone 22.9%, but together they reach 29.2%: they carry different information. Even so, hand-made features cannot tell apart most species with similar green leaves. This is the result the CNN has to beat.

![Confusion matrix of the SVM on the test set](docs/confusion_svm.png)

### Transfer learning and fine-tuning

[MobileNetV2](https://keras.io/api/applications/mobilenet/) is a CNN that was already trained on the 1.4 million photos of ImageNet. Its layers know how to detect edges, textures and shapes, so the model reuses them and only adds a new final layer for the 15 species. It is trained in two phases, in [`notebooks/04_transfer_learning.ipynb`](notebooks/04_transfer_learning.ipynb):

1. **Frozen base.** MobileNetV2 stays as it is and only the new final layer learns: 19,215 parameters out of 2.2 million.
2. **Fine-tuning.** The last 54 layers of MobileNetV2 are unfrozen and trained with a very small learning rate (0.00001), so they adapt to our tree photos without forgetting what they learned. Their BatchNormalization layers stay frozen.

Both phases use data augmentation (random flips, rotations, zoom and contrast), dropout, class weights (*Pinus pinea* has fewer photos) and early stopping on the validation loss.

![Training curves of MobileNetV2 on 8,412 photos, frozen and then fine-tuned](docs/training_curves.png)

**What the curves show** (8,412 training photos). With the base frozen (grey), validation accuracy stops at about 58% after only 4 epochs, and training accuracy is no higher: the new final layer has learned all it can from fixed features. Fine-tuning lifts validation accuracy to about 74%. After that, it stops improving while the training accuracy keeps rising: the model starts to memorise the training photos. Early stopping keeps the best epoch (the dot) and throws away the rest. The dashed line is the SVM on the original 620 validation photos, as a reference.

**What fine-tuning adds.** It gains almost 15 points of top-1 over the frozen model, and all 15 species improve. The biggest jumps are *Cercis siliquastrum* and *Melia azedarach*, whose F1 scores go from 0.43 to 0.71 and from 0.47 to 0.73.

### More photos

The first models were trained on 2,891 photos. The validation accuracy had stopped at about 65% while training kept rising to 86%, so the limit was the amount of data, not the model. A second download nearly tripled the training photos, and the same notebook was run again without any change:

- **The frozen model does not improve** (55.2% → 54.8%, a difference of 2 test photos). Its features are fixed and only the last layer learns, so more examples of the same kind do not help it.
- **The fine-tuned model gains 6 points**: 63.4% → **69.4%** top-1, which is 37 more test photos right, and 85.2% → **90.8%** top-3. The gap between training and validation accuracy roughly halves, from about 21 to about 11 points.
- **13 of the 15 species improve.** The biggest jumps are *Brachychiton populneus* (F1 from 0.53 to 0.69), *Pyrus calleryana* (0.65 → 0.78), *Cupressus sempervirens* and *Pinus halepensis* (+0.12 each).

The test result (69.4%) is a little below the validation result (about 74%). This is expected: the validation set was used to choose the best epoch, so its result is slightly optimistic.

**Where it still fails.** The hardest species are *Quercus ilex* (F1 0.54), often taken for *Ligustrum lucidum*, since both are evergreens with dark, glossy leaves, *Styphnolobium japonicum* (0.57) and *Celtis australis* (0.59), which is still mixed up with *Ulmus pumila*. *Ligustrum lucidum* and *Platanus × acerifolia* act as "default" answers: they find 89% and 83% of their real photos, but only 58% and 54% of the photos labelled with their names really are.

**How sure the model is.** On the validation set, when the model is at least 70% sure (two thirds of the photos) it is right 88% of the time, and when it is at least 90% sure (about half of the photos), 95% of the time. The API uses this: its `sure` field is true only when the model is at least 70% sure. Otherwise the test panel shows a "Not sure" warning with the three most likely species, and the Unity app does the same.

![Confusion matrix of the fine-tuned MobileNetV2 on the test set](docs/confusion_finetuned.png)

### Adding the location

The city's inventory says where each of its trees stands, so the user's location is a strong hint: if most trees within 30 m are plane trees, a doubtful photo is probably a plane tree too. [`notebooks/05_location.ipynb`](notebooks/05_location.ipynb) combines both hints:

```
score = probability from the photo × (share of the species among the inventory trees within the radius) ^ weight
```

The scores are then scaled to add up to 1. Every species gets one imaginary tree nearby, so the map never rules one out completely. With no trees nearby (outside Barcelona, for example) every species gets the same share and the answer is the photo's.

The photos come from iNaturalist and were not taken at the trees of the inventory, so the location is **simulated**: each validation and test photo is placed next to a random inventory tree of its own species, with 10 m of GPS error, five times per photo. The radius (30 m) and the weight (4) were chosen on the validation set, and the test set was used once:

| Method | Test top-1 | Test top-3 |
| --- | --- | --- |
| Photo only (the model) | 69.4% | 90.8% |
| Map only (most common species within 30 m) | 65.9% | 95.6% |
| Photo + location | **90.5%** | **99.5%** |

- **The two hints complement each other.** Neither the photo nor the map reaches 70% alone, but together they get 9 of every 10 photos right.
- **The weakest species gain the most:** *Quercus ilex* goes from 40% to 86% of its photos found, *Styphnolobium japonicum* from 51% to 88% and *Celtis australis* from 57% to 89%.
- **A worse GPS still helps.** With 30 m of GPS error, photo + location gets 77.0%.
- **The 70% threshold still works.** With the location, 94% of the answers are sure, and 94% of those are right.
- **The simulation is optimistic.** It assumes that the tree is in the inventory (streets and parks, not private gardens), that the GPS works and that the photo is of the tree next to the user.

![Validation accuracy for each search radius: photo + location, map only and photo only](docs/location_validation.png)

## Try the model

You do not need to train anything: the trained model is published as a [release](../../releases/latest).

1. Set up Python, once:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows (on macOS / Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```

2. Download `mobilenetv2_finetuned.keras` from the [latest release](../../releases/latest) and put it in the `models/` folder.
3. Start the API with `python src/api.py`. It takes about a minute to load the model and then listens on port 5000. Open <http://localhost:5000/docs> (or <http://localhost:5000/redoc>) to read its documentation and try every endpoint from the browser.
4. In a second terminal, with the environment activated, start the test panel with `streamlit run src/panel.py`. It opens <http://localhost:8501>.

### The API

[`src/api.py`](src/api.py) is a [FastAPI](https://fastapi.tiangolo.com/) server with four endpoints:

| Endpoint | What it does |
| --- | --- |
| `GET /` | Says whether the server is running. The Unity app checks it when a scene starts. |
| `POST /process` | Receives a photo (JPEG or PNG) in the form field `file`, and optionally the user's location in `lat` and `lon`, and answers with the species as JSON. |
| `GET /species` | The 15 species the model knows, most common first (`?sort=name` for alphabetical order). |
| `GET /species/{name}` | One species by its scientific name, for example `/species/Celtis_australis`. |

This is the main part of the real answer of `POST /process` to a photo of plane tree leaves:

```json
{
  "species": "Platanus x acerifolia",
  "common_name_es": "Plátano",
  "common_name_ca": "Plàtan",
  "trees_in_barcelona": 43928,
  "confidence": 0.988,
  "sure": true,
  "top3": [
    {"species": "Platanus x acerifolia", "common_name_es": "Plátano", "common_name_ca": "Plàtan", "trees_in_barcelona": 43928, "confidence": 0.988},
    {"species": "Styphnolobium japonicum", "common_name_es": "Acacia del Japón", "common_name_ca": "Acàcia del Japó", "trees_in_barcelona": 10895, "confidence": 0.006},
    {"species": "Pinus pinea", "common_name_es": "Pino piñonero", "common_name_ca": "Pi pinyoner", "trees_in_barcelona": 8232, "confidence": 0.002}
  ]
}
```

- **`sure`** is true when the confidence is at least 0.70. On the validation set, those answers were right 88% of the time.
- **Location (optional).** With the form fields `lat` and `lon`, the API counts the inventory trees of each species within 30 m (a KDTree finds them in microseconds) and combines them with the photo as in notebook 05. The answer then has a `location` field with the number of trees nearby, the most common species and what the photo alone said. Without `lat` and `lon` the answer is the same as before, so the Unity app needs no change. This needs the inventory files in `data/raw/`; without them the API uses the photo only, and `GET /` says so.
- **Extra details.** The answer also has `image` (file name, format, width, height and size of the photo received), `processing_ms` and `timestamp`. The Unity app ignores them; the test panel shows them.
- **Common names and number of trees** come from the city's tree inventory, exported by notebook 01 to [`data/species_info.csv`](data/species_info.csv).
- **Same preparation as in training.** Each photo is turned upright using the rotation that phones save in the file, converted to RGB, cropped to a centred square and resized to 224 × 224. If the server prepared photos differently from training, the model would get worse without any warning.
- **Clear errors.** An empty file, one that is not an image, or only one of `lat` and `lon` gets a 400, a file over 10 MB a 413, and a request without the `file` field or with `lat` or `lon` out of range a 422, each with a `detail` that says why. Every answer and error is described in `/docs`, generated from the Pydantic models in the code.
- **Fast from the first photo.** The model is loaded once, when the server starts, and makes a warm-up prediction, so the first photo is as quick as the rest. Reading the photo and running the model happen in a worker thread, so the server keeps answering other requests in the meantime.
- **Reachable from a phone.** The server listens on every network of the computer, so a phone on the same Wi-Fi can call `http://<computer IP>:5000/process`. On Windows, allow Python through the firewall for private networks the first time.

### The test panel

![Streamlit test panel: a Japanese pagoda tree identified with 99% confidence, its top 3 and the photos of the session](docs/streamlit_panel.png)

[`src/panel.py`](src/panel.py) is a [Streamlit](https://streamlit.io/) page. It does not load the model: it sends the photo to the API exactly as the Unity app does, so it tests the whole chain. The sidebar shows whether the API is running, and the page has six tabs:

- **Identify:** upload a photo or take one with the webcam and press **Identify**. It shows the species, the confidence, how many trees of that species Barcelona has, the answer time, the top 3 and the full JSON, plus a list of the photos identified in the session. Optionally, choose a location: next to a random inventory tree of a species (simulated, handy for a demo outside Barcelona) or typed coordinates. A small map shows the point and the trees around it, and the answer says what the location added.
- **History:** every identification made with the panel, saved in `data/history.csv`, so it is still there after reloading the page or restarting the panel. It shows how many photos were identified, the share of sure answers, a table, a chart of the species identified most, a CSV download and a two-step delete. Only the answer is saved, never the photo.
- **Chat:** a small chatbot that answers questions about the 15 species, the last answer, the history and the model, in English, Spanish or Catalan. It uses rules, not an AI model: [`src/chatbot.py`](src/chatbot.py) looks for a species name or a keyword in the question and answers with the project's own data, so it needs no API key or internet connection.
- **Map:** where the trees of a species are in Barcelona, one dot per tree of the city's inventory. It starts on the last species identified. It needs the inventory files in `data/raw/` (see [`data/README.md`](data/README.md)).
- **Species:** the 15 species the model knows and how many trees of each the city has.
- **Model:** the results table, the training curves, the confusion matrix, the results with the location and the model's limits.

![Identify tab with a simulated location: the point on a small map and what the trees nearby added to the answer](docs/streamlit_location.png)

![Chat tab: questions in Spanish and English about the lookalikes of the holm oak and the accuracy of the model](docs/streamlit_chat.png)

![Map tab: the 10,895 Japanese pagoda trees of Barcelona, one green dot each](docs/streamlit_map.png)

**A limit to keep in mind.** The model only knows its 15 species and always picks one of them: it cannot say "this is not a tree". A photo of something else gets one of the 15 names, usually with a low confidence, so `sure` is the field to check.

## The Unity app

The Unity project is in [`unity/BarcelonaTreesAR`](unity/BarcelonaTreesAR). It has two scenes that share the same scripts: one to show the app in a classroom without trees, and one with augmented reality.

### Plaza: a virtual square

![Virtual plaza with a green label above a tree and the top 3 on the left](docs/unity_plaza.png)

Twelve trees, each with a photo from the test set on a panel at eye level: ten that the model gets right with confidence and two where it is not sure. You walk with **W A S D**, look around holding the **right mouse button**, aim the white viewfinder at a photo and press **Identify** (or Space).

### WebcamAR: augmented reality with Vuforia

![Webcam view: a phone showing a photo of a tipu tree, identified as Tipuana tipu with 92%](docs/unity_webcam_ar.png)

The camera is a [Vuforia](https://developer.vuforia.com/) `ARCamera`, which shows the real webcam image and draws the 3D objects on top of it. You hold a real leaf, or a photo on a phone, inside the viewfinder and press **Identify**:

- **Any leaf or photo** gets identified, and the label floats in front of the camera.
- **The holm oak photo** (`Quercus_ilex_412226377.jpg`) is also an `ImageTarget`: Vuforia knows that exact image, so the label sticks to it, follows it when you move the phone and grows or shrinks as you bring it closer or further away (the GIF at the top). Vuforia only finds the image; the species still comes from the model.

### How it works

1. **Capture.** At the end of the frame, [`TreeIdentifier.cs`](unity/BarcelonaTreesAR/Assets/Scripts/TreeIdentifier.cs) copies the screen, keeps the square inside the viewfinder and encodes it as a JPEG. The old label is hidden first, so it is not in the photo.
2. **Send.** A coroutine posts the JPEG to `/process` with `UnityWebRequest`, in the same form field `file` as the test panel, and reads the answer with `JsonUtility`.
3. **Show.** An invisible ray from the centre of the screen finds the tree (or the image) in front of the camera. A TextMeshPro label appears over it (above the tree in the plaza, on the photo with the webcam), green when `sure` is true and yellow with "Not sure" otherwise, always turned towards the camera. The top 3 appears on the left.

What had to be fixed along the way:

- **Colours.** URP post-processing (tonemapping, bloom) changed the colours of the photos and lowered the confidence, so it is turned off on the camera.
- **Framing.** The model is sensitive to what is in the picture: sending the whole screen, with sky and ground, gave much lower confidences. The viewfinder sends only the centre square.
- **Vuforia's capture.** In Play Mode Vuforia leaves its 640 × 480 webcam texture as the active render target, so the script points back to the screen (`RenderTexture.active = null`) before capturing.
- **Finding the image.** The ImageTarget needs a thin collider the size of the photo. With a box much bigger than the photo, the camera can end up inside it, and a ray that starts inside a collider does not detect it: the label never stuck to the photo until the box was fitted. The script also checks every object the ray goes through (`Physics.RaycastAll`), not only the first one.
- **Tracking.** The label is shown only while the image is really *Tracked*, not when Vuforia only estimates where it is, and [`SmoothFollow.cs`](unity/BarcelonaTreesAR/Assets/Scripts/SmoothFollow.cs) smooths the small jumps of the tracking.

### Run it

1. Start the API as in [Try the model](#try-the-model). Unity calls `http://127.0.0.1:5000/process`, so both must run on the same computer.
2. Open `unity/BarcelonaTreesAR` with **Unity 6.6** (6000.6.3f1) from Unity Hub.
3. Open `Assets/Scenes/Plaza` and press Play.

For the **WebcamAR** scene you also need Vuforia, which is not stored in this repository (it is PTC's software, with its own licence):

1. Download the Vuforia Engine package for Unity from the [Vuforia developer portal](https://developer.vuforia.com/downloads/sdk) and import it with **Assets > Import Package > Custom Package**. Until then, Unity reports that the Vuforia package is missing.
2. Create a free licence key in the portal. Select the `ARCamera`, click **Open Vuforia Engine configuration** and paste it. The key is saved in `Assets/Resources/VuforiaConfiguration.asset`, which `.gitignore` keeps out of Git: it is personal, like a password.
3. Open `Assets/Scenes/WebcamAR`, press Play and allow the webcam.

## Repository structure

```
barcelona-trees-ar/
├── data/
│   ├── README.md                    how to download the data
│   ├── species_info.csv             common names and number of trees of each species
│   ├── history.csv                  identifications saved by the panel (not in Git)
│   ├── raw/                         original data (not in Git)
│   └── processed/
│       └── splits.csv               train / validation / test split
├── docs/                            charts and screenshots used in this README
├── models/                          trained models (not in Git, see Releases)
├── notebooks/
│   ├── 01_exploration.ipynb         tree inventory, species choice and species info
│   ├── 02_prepare_data.ipynb        photo checks and split (both downloads)
│   ├── 03_classical_baseline.ipynb  colour + texture features and SVM
│   ├── 04_transfer_learning.ipynb   MobileNetV2, frozen and then fine-tuned
│   └── 05_location.ipynb            how much the trees around the user help
├── src/
│   ├── download_inaturalist.py      first photo download
│   ├── download_more_inaturalist.py second download, without repeating photos
│   ├── api.py                       FastAPI server: photo (and location) in, species out
│   ├── panel.py                     Streamlit panel: identify, history, chat, map, species, results
│   ├── chatbot.py                   rule-based chatbot of the panel's Chat tab
│   └── copy_photos_to_unity.py      copies the plaza photos and writes their credits
├── unity/BarcelonaTreesAR/          Unity project
│   └── Assets/
│       ├── Scenes/                  Plaza and WebcamAR
│       ├── Scripts/                 C# scripts (capture, API call, label, plaza, camera)
│       ├── Prefabs/                 Tree and TreeLabel
│       └── Photos/                  12 test photos and CREDITS.md
├── README.md                        this README in English
├── README.es.md                     this README in Spanish
└── requirements.txt
```

## Train it yourself

With Python set up as in [Try the model](#try-the-model), download the data following [`data/README.md`](data/README.md) and run the notebooks in order. The random seeds are fixed, so you get the same split and, on the same machine, the same results. Notebook 04 runs on a normal laptop CPU and takes about 2 hours.

Notebook 03 (SVM) was run before the second download. To repeat its result, keep only the rows of `splits.csv` whose `source` is `inaturalist`.

## Data sources and licences

- **Tree inventory:** Ajuntament de Barcelona, [Open Data BCN](https://opendata-ajuntament.barcelona.cat/), CC BY 4.0.
- **Photos:** iNaturalist observers. Each photo keeps its own Creative Commons licence (CC0, CC BY, CC BY-NC, CC BY-SA or CC BY-NC-SA). The download script saves the author and licence of every photo. The training photos are not redistributed here; only the 12 photos of the Unity plaza are, with their authors and licences in [`CREDITS.md`](unity/BarcelonaTreesAR/Assets/Photos/CREDITS.md).
- **Vuforia Engine:** PTC. Not included; download it and use your own licence key.
- **Code:** MIT licence, see [`LICENSE`](LICENSE).

## Author

Àlex Coromina Sayós · RAIA course project, 2026.
