# PlateCheck AI

Computer vision for consistent meals and portions. It checks an egg bite's appearance (ResNet-18 transfer learning) and portion weight
(read from the scale in the same photo) and answers PASS or REVIEW. Course project for
MSAIS 5305 Deep Learning and a student proof of concept for Kitchens + Kocktails.

## Purpose

A kitchen needs every egg bite to look and weigh the same before it goes out. Checking by
eye is slow and inconsistent between staff. PlateCheck AI turns one phone photo of the egg
bite on a kitchen scale into a quick PASS/REVIEW decision:

- **Appearance:** a ResNet-18 model (ImageNet weights, fine-tuned) scores whether the
  cheese topping meets the standard. Partially melted cheese is fine; missing cheese or
  cheese less than about 30% melted goes to REVIEW.
- **Portion:** the scale's display is read from the same photo; 55–75 g passes (target 60 g).

## Team

| Name | GitHub username |
|---|---|
| Rickett Layne | [@rickettlayne](https://github.com/rickettlayne) |

## Setup requirements

- Python 3.11, 3.12 or 3.13 (PyTorch 2.8 has no 3.14 build yet) and Git.
- About 1 GB of free disk space for PyTorch; internet for the first install only.
- The trained model (`models/appearance.pt`) is included, so no training or photos are
  needed to run the app. The training photos are private and are not in this repository.
- Optional on a Mac: Xcode Command Line Tools to build the Vision text helper (see below).

## Project layout

| Path | What it holds |
|---|---|
| `app.py`, `pages/` | Streamlit app and the Model evaluation page |
| `src/` | Training, evaluation, auto-crop, scale reader and explanations |
| `config/` | Weight and appearance standards, model settings, photo manifest |
| `models/` | Trained model and its metadata |
| `results/evaluation/` | Test metrics, confusion matrix, per-photo predictions |
| `scripts/` | Photo import, phone-QR start script |
| `tests/` | Unit tests (`python -m unittest discover -s tests`) |
| `docs/` | Results, slide deck, study guide |

## Quick start (for reviewers)

The trained model is included, so you can run the app without the training photos.
You need Python 3.11, 3.12 or 3.13 (PyTorch 2.8 has no 3.14 build yet) and Git. The first install downloads about 1 GB (PyTorch).

**Mac or Linux (Terminal):**

```bash
git clone https://github.com/rickettlayne/platecheck-ai.git
cd platecheck-ai
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-train.txt
.venv/bin/python -m streamlit run app.py
```

**Windows (PowerShell):**

```powershell
git clone https://github.com/rickettlayne/platecheck-ai.git
cd platecheck-ai
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements-train.txt
.venv\Scripts\python -m streamlit run app.py
```

**Sample egg-bite photos:** [download from Dropbox](https://www.dropbox.com/scl/fo/v46232r45a68yd3vzv0e1/AC45DWuKb6n5owM3lOgPLWU?rlkey=uce80tiqa8ejzhb1y349lkwgu&st=pam1h4a0&dl=0), then upload one in the app.

Your browser opens http://localhost:8501. Upload a photo of an egg bite on a scale and
select **Check Egg Bite**. If the scale can't be read, type the weight in grams.
The **Model evaluation** page in the sidebar shows the test results. Press Control+C in
the terminal to stop the app. Without the photos, retraining is not possible, but every
test that doesn't need them runs with `python -m unittest discover -s tests`.

## Run the prototype

From this project folder in the VS Code terminal:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m streamlit run app.py
```

To use a phone on the same Wi-Fi, start with `.venv/bin/python scripts/start.py` instead: it prints a QR code of the app's network address in Terminal. The sidebar also has an **Open on your phone** QR code. The address is worked out fresh at each start.

Open the local URL printed in the terminal (normally http://localhost:8501).
Leave the terminal running; press Control+C to stop the app. On this Mac the
environment is already created, so only the final command is needed to restart it.

Upload a JPEG/PNG (or take a camera photo) with the egg bite on the scale. The app
reads the scale display in that same photo and fills in the weight. Check the
number against the photo and select **Check Egg Bite**. The app finds the egg bite
in the snapshot and crops to it automatically (`src/autocrop.py`); a collapsed
"Adjust the crop" panel is there only if it can't find one.

Under the result, a plain-language line explains the appearance score ("Below the
standard", "Borderline", "Clearly meets the standard") and, when it falls short, a
likely cause taken from the most similar photos the owner flagged ("cheese missing or
too little" or "cheese not melted enough"). **What does the appearance score mean?** lists what the
model checks for. (A class activation map was tried and dropped: it highlighted the dish,
not the cheese, which would mislead staff.) The model itself only knows acceptable vs needs review, so
the cause is a hint, not a diagnosis. The "I zeroed the scale" box starts checked; untick it if the dish
wasn't tared. The result shows a large green check (PASS), red X (REVIEW) or grey
! (NOT READY). Without a trained model the
overall result is **NOT READY**. The owner-confirmed target is **60 g**, with an inclusive
**55–75 g** range in `config/weight-standards.json`. Each submitted check is saved
to `results/predictions.csv`, including whether the weight came from the scale
photo, was typed, or was skipped (uploaded photos are not copied; a camera photo is
saved only with its check). Changing an input clears the previous result.

### Weight from the scale photo

When a photo is added, `src/scale_display.py` finds the scale's blue-lit
seven-segment display, tries it at all four rotations (the scale is sideways in
some photos), and reads the digits. The small lit mark under the digits is the
scale's **g** unit marker, not a decimal point, so "6 8 g" is 68 g; the reader only
prefers readings where it sees that mark. The scale weighs in grams, so every reading
is filled in as grams.

- **Read:** the weight box fills in, with a note to check it against the photo.
- **Nothing readable:** type the weight, or select **Skip weight**. Skipping never counts as a passing portion.

Typing over a filled-in weight is always allowed, and **Read the scale again**
retries. Changing photos clears the weight and tare confirmation.

Accuracy on the 48 owner photos with a recorded weight (December 1, 2026):
**46 read correctly and filled in automatically**, **0 misread**, 2 not read
(004, 013), so the weight is typed. See
`docs/RESULTS.md`.

If the display reader finds nothing on a Mac, the app also tries Apple's local
Vision text recognition. On another Mac with Xcode Command Line Tools installed,
build that helper once from the project folder:

```bash
mkdir -p build
swiftc scripts/read_text.swift -o build/read_text
```

Other platforms use the display reader plus typing.

The current local photo manifest is imported from the owner's `photos_v2.csv`.
Its already-corrected gram values are preserved numerically and displayed as
whole numbers. The latest confirmed range is 55–75 g inclusive (raised from 70 g by the owner on Dec 1), with a 60 g target.

To run the private-photo regression tests without committing photos:

```bash
PLATECHECK_TEST_PHOTOS=/path/to/egg_bite_pics .venv/bin/python -m unittest discover -s tests -v
```

Run the automated checks with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Run the demo (home or in class)

On the Mac that trained the model (the project is in `~/Desktop/DL - Project/platecheck-ai`):

```bash
cd ~/Desktop/"DL - Project"/platecheck-ai
.venv/bin/python -m streamlit run app.py
```

The browser opens http://localhost:8501 (open it yourself if not). No internet is
needed once the model is trained. Press Control+C in Terminal to stop.

Demo flow: upload a photo from `data/raw/egg_bites/` (or take one), check the
weight it read, then **Check Egg Bite**. Nothing else to set. The **Evaluation** page (left sidebar) shows the test
metrics and saved checks.

Honest demo photos come from the held-out test set (the model never trained on them):

| Photo | Label | Grams | What it shows |
|---|---|---|---|
| egg_039.jpg | acceptable | 73 | Clean **PASS**: good appearance and within 55–75 g |
| egg_038.jpg | acceptable (training photo) | 77 | Appearance passes, but REVIEW for overweight: two independent checks |
| egg_050.jpg | review (no cheese) | 64 | Weight is fine, appearance sends it to REVIEW |
| egg_053.jpg | review (no cheese) | 50 | Both checks fail: no cheese and underweight |
| egg_025.jpg | review (unmelted cheese) | 73 | A known miss: passes at the 0.30 pass mark |

A fresh egg bite photographed live (55–75 g, cheese at least ~30% melted) also makes a
good PASS demo.

Presenting from a different computer: clone the repo and follow the Quick start. The
trained model and evaluation results are included in the repository.

## Train and evaluate the appearance model

Install the training packages once (PyTorch 2.8.0, torchvision 0.23.0, scikit-learn,
Matplotlib), then record the resolved versions:

```bash
.venv/bin/python -m pip install -r requirements-train.txt
.venv/bin/python -m pip freeze > requirements-train-lock.txt
```

Put the original photos in `data/raw/egg_bites/` and the labeled manifest in
`data/metadata/photos.csv` (columns: `filename`, `sha256`, `sample_id`, `batch_id`,
`appearance_label`, `measured_food_g`, `split`, `notes`; extra columns are kept).
Labels must be `acceptable` or `appearance_review`; blank labels are left out, never guessed.
The egg bite is cropped automatically for training, evaluation and the app. To
override, pass `--crops` with a JSON file (image sha256 → normalized box).
These folders are git-ignored, so photos never reach GitHub.

To import the owner's photos (folders or .zip files) using the reviewed manifest
`config/photos_v3.csv` (53 photos: 22 acceptable, 31 review after the Dec 1 cheese relabel; photos are matched by hash, so camera filenames
are fine) and the reviewed crops in `config/photo-crops.json`:

```bash
.venv/bin/python scripts/import_photos.py ~/Dropbox/PlateCheckAI ~/Downloads/PlateCheckAIMoreDefects.zip
```

```bash
.venv/bin/python -m src.train      # splits by batch, trains on train+val, picks the threshold by 5-fold CV
.venv/bin/python -m src.explain    # saves similar-photo references for the "likely cause" hint
.venv/bin/python -m src.evaluate   # one run on the untouched test split
.venv/bin/python -m src.crossval   # supplementary 5-fold grouped estimate for tiny datasets
```

Training settings live in `config/model-settings.json`. The split is written to
`data/metadata/photos_split.csv`; the model and its metadata to `models/`; test
metrics, the confusion matrix and per-photo predictions to `results/evaluation/`.
The first run downloads the ImageNet ResNet-18 weights, so it needs internet once.
Restart the app afterwards: it then shows **PASS** or **REVIEW** with reasons,
saves every check to `results/predictions.csv`, and the **Evaluation** page shows
the test metrics and lets you export saved checks.

First results are in [docs/RESULTS.md](docs/RESULTS.md).

## Start here

Read [DESIGN.md](DESIGN.md) before writing code. It contains the prototype scope, proposed architecture, data plan, visual style, pending decisions, and laptop handoff updated November 18, 2026.

Photos and recipe details are not included in this repository; the trained model and test results are.

## Working across computers

1. In GitHub Desktop, select this repository and fetch/pull before starting work.
2. Open that same local repository folder in Codex.
3. Ask Codex to read DESIGN.md and inspect the current files before continuing.
4. Review your changes, commit, and push before switching computers.

Repository: https://github.com/rickettlayne/platecheck-ai

To verify the design reached another computer, open DESIGN.md and check for **Laptop handoff — November 18, 2026**.

## Presentation and study guide

- Slide deck (PDF): [docs/PlateCheck_AI_slide_deck.pdf](docs/PlateCheck_AI_slide_deck.pdf)
- Study guide: [docs/STUDY_GUIDE.md](docs/STUDY_GUIDE.md)
- Deck source and speaker notes: [docs/presentation/](docs/presentation/)
