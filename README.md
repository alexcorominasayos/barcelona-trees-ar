# Barcelona Trees AR

Point your phone at a street tree in Barcelona and find out which species it is, shown as a 3D label in augmented reality.

This repository holds the **AI part** of the project: the data, the image classification models and, later, the API that the AR app will call. It is a university project for the RAIA course (Augmented Reality + Artificial Intelligence).

> **Work in progress.** The project is built step by step and this README is updated at each milestone.

## How it will work

```
Unity AR app ──photo (JPEG)──▶ FastAPI  POST /process ──▶ CNN model
     ▲                                                       │
     └──── JSON: species, common name, pollen allergy level ◀┘
```

A Streamlit panel will let anyone test the model from a browser, without Unity.

## Progress

- [x] Choose the species from the Barcelona tree inventory
- [x] Collect and clean the training photos
- [x] Split them into train, validation and test sets
- [x] Classical baseline: colour and texture features + SVM
- [x] Transfer learning with a pretrained CNN (Keras)
- [x] Fine-tuning
- [x] Nearly triple the training photos with a second download
- [ ] FastAPI server
- [ ] Streamlit test panel
- [ ] Unity AR app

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

**How sure the model is.** On the validation set, when the model is at least 70% sure (two thirds of the photos) it is right 88% of the time, and when it is at least 90% sure (about half of the photos), 95% of the time. The app will use this: it gives a single answer only when the model is sure, and otherwise shows the three most likely species or asks for a closer photo.

![Confusion matrix of the fine-tuned MobileNetV2 on the test set](docs/confusion_finetuned.png)

## Repository structure

```
barcelona-trees-ar/
├── data/
│   ├── README.md                    how to download the data
│   ├── raw/                         original data (not in Git)
│   └── processed/
│       └── splits.csv               train / validation / test split
├── docs/                            charts used in this README
├── models/                          trained models (not in Git)
├── notebooks/
│   ├── 01_exploration.ipynb         tree inventory and species choice
│   ├── 02_prepare_data.ipynb        photo checks and split (both downloads)
│   ├── 03_classical_baseline.ipynb  colour + texture features and SVM
│   └── 04_transfer_learning.ipynb   MobileNetV2, frozen and then fine-tuned
├── src/
│   ├── download_inaturalist.py      first photo download
│   └── download_more_inaturalist.py second download, without repeating photos
└── requirements.txt
```

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (on macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Then download the data following [`data/README.md`](data/README.md) and run the notebooks in order. The random seeds are fixed, so you get the same split and, on the same machine, the same results. Notebook 04 runs on a normal laptop CPU and takes about 2 hours.

Notebook 03 (SVM) was run before the second download. To repeat its result, keep only the rows of `splits.csv` whose `source` is `inaturalist`.

## Data sources and licences

- **Tree inventory:** Ajuntament de Barcelona, [Open Data BCN](https://opendata-ajuntament.barcelona.cat/), CC BY 4.0.
- **Photos:** iNaturalist observers. Each photo keeps its own Creative Commons licence (CC0, CC BY, CC BY-NC, CC BY-SA or CC BY-NC-SA). The download script saves the author and licence of every photo, and the photos are not redistributed here.
- **Code:** MIT licence, see [`LICENSE`](LICENSE).

## Author

Àlex Coromina Sayós · RAIA course project, 2026.
