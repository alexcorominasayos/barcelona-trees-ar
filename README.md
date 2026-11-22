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
- [ ] FastAPI server
- [ ] Streamlit test panel
- [ ] Unity AR app

## Data

### Which species?

The Barcelona tree inventory from [Open Data BCN](https://opendata-ajuntament.barcelona.cat/) lists **222,975 trees**. Leaving palms aside, the **15 most common species cover 70% of the trees**, so the model starts with those 15.

![Top 15 species in Barcelona](docs/top_species.png)

![Share of trees covered by the most common species](docs/species_coverage.png)

### Photos

- **Source:** 4,500 research-grade photos from [iNaturalist](https://www.inaturalist.org/), 300 per species, only with open licences and only one photo per observation, so that several near-identical shots of the same tree do not end up split between training and test. They are downloaded with [`src/download_inaturalist.py`](src/download_inaturalist.py).
- **Manual cleaning:** photos where the tree cannot be identified were removed: distant landscapes, overexposed shots and photos with the species name written on them (the model could learn to read the text instead of looking at the leaves).
- **Checks in code:** no broken files and all in RGB. 9 photos smaller than 224 px were left out, giving **4,131 photos** in total.
- **Split:** stratified 70 / 15 / 15 with a fixed random seed, so each set keeps the same proportion of every species: **2,891 train, 620 validation and 620 test**. The exact split is saved in [`data/processed/splits.csv`](data/processed/splits.csv).

![Photos per species after cleaning](docs/photos_per_species.png)

The photos themselves are not stored in this repository. [`data/README.md`](data/README.md) explains how to download all the data.

## Results

All models are compared on the same 620 test photos, which are used only once per model.

| Model | Features | Test top-1 | Test top-3 |
| --- | --- | --- | --- |
| Random guess | – | 6.7% | 20.0% |
| SVM (RBF kernel, C = 10, balanced class weights) | HSV colour histogram + LBP texture | 26.9% | 54.8% |
| MobileNetV2, frozen (transfer learning) | Learned on ImageNet, reused as they are | 55.2% | 79.0% |
| MobileNetV2, fine-tuned | ImageNet features, last layers adapted to our trees | **63.4%** | **85.2%** |

*Top-3: the right species is among the model's three most likely answers.*

### Classical baseline

**What the classical baseline shows.** On the validation set, colour alone reaches 23.2% and texture alone 22.9%, but together they reach 29.2%: they carry different information. Even so, hand-made features cannot tell apart most species with similar green leaves. This is the result the CNN has to beat.

![Confusion matrix of the SVM on the test set](docs/confusion_svm.png)

### Transfer learning and fine-tuning

[MobileNetV2](https://keras.io/api/applications/mobilenet/) is a CNN that was already trained on the 1.4 million photos of ImageNet. Its layers know how to detect edges, textures and shapes, so the model reuses them and only adds a new final layer for the 15 species. It is trained in two phases, in [`notebooks/04_transfer_learning.ipynb`](notebooks/04_transfer_learning.ipynb):

1. **Frozen base.** MobileNetV2 stays as it is and only the new final layer learns: 19,215 parameters out of 2.2 million.
2. **Fine-tuning.** The last 54 layers of MobileNetV2 are unfrozen and trained with a very small learning rate (0.00001), so they adapt to our tree photos without forgetting what they learned. Their BatchNormalization layers stay frozen.

Both phases use data augmentation (random flips, rotations, zoom and contrast), dropout, class weights (*Pinus pinea* has fewer photos) and early stopping on the validation loss.

![Training curves of MobileNetV2, frozen and then fine-tuned](docs/training_curves.png)

**What the curves show.** Fine-tuning lifts the validation accuracy from about 55% to about 65%. After that, it stops improving while the training accuracy keeps rising: the model starts to memorise the training photos. Early stopping keeps the best epoch (the dot) and throws away the rest.

**What fine-tuning adds.** It gains 8 points of top-1 over the frozen model, and all 15 species improve. The biggest jump is *Melia azedarach*, whose F1 score goes from 0.40 to 0.65. The test result (63.4%) is close to the validation result (about 65%), so the model works just as well on photos it has never seen.

The hardest species now are *Brachychiton populneus*, *Styphnolobium japonicum* and *Ulmus pumila*. *Ligustrum lucidum* is the model's "default" answer: it finds 86% of the real ones, but only 58% of the photos it labels as *Ligustrum* really are.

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
│   ├── 02_prepare_data.ipynb        photo checks and split
│   ├── 03_classical_baseline.ipynb  colour + texture features and SVM
│   └── 04_transfer_learning.ipynb   MobileNetV2, frozen and then fine-tuned
├── src/
│   └── download_inaturalist.py      photo download script
└── requirements.txt
```

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (on macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Then download the data following [`data/README.md`](data/README.md) and run the notebooks in order. The random seeds are fixed, so you get the same split and, on the same machine, the same results. Notebook 04 runs on a normal laptop CPU; fine-tuning takes about 30 minutes.

## Data sources and licences

- **Tree inventory:** Ajuntament de Barcelona, [Open Data BCN](https://opendata-ajuntament.barcelona.cat/), CC BY 4.0.
- **Photos:** iNaturalist observers. Each photo keeps its own Creative Commons licence (CC0, CC BY, CC BY-NC, CC BY-SA or CC BY-NC-SA). The download script saves the author and licence of every photo, and the photos are not redistributed here.
- **Code:** MIT licence, see [`LICENSE`](LICENSE).

## Author

Àlex Coromina Sayós · RAIA course project, 2026.
