# PlateCheck AI

Computer vision for consistent meals and portions. Course project for MSAIS 5305 Deep
Learning and a student proof of concept for Kitchens + Kocktails.

## Purpose

A kitchen needs every egg bite to look and weigh the same before it goes out. Checking by
eye is slow and inconsistent between staff. PlateCheck AI turns one photo of the egg bite
on a kitchen scale into a quick **PASS** or **REVIEW** decision:

- **Appearance:** a ResNet-18 model (ImageNet weights, fine-tuned) scores whether the
  cheese topping meets the standard. Partially melted cheese is fine; missing cheese or
  cheese less than about 30% melted goes to REVIEW.
- **Portion:** the scale's display is read from the same photo; 55–75 g passes (target 60 g).
  If the scale can't be read, the weight can be typed.

## Team

| Name | GitHub username |
|---|---|
| Rickett Layne | [@rickettlayne](https://github.com/rickettlayne) |

## Setup instructions

- Python 3.11, 3.12 or 3.13 (PyTorch 2.8 has no 3.14 build yet) and Git.
- About 1 GB of free disk space; the first install downloads PyTorch, so it needs internet once.
- The trained model (`models/appearance.pt`) is included, so no training or photos are
  needed to run the app. The training photos are private and are not in this repository.
- Sample egg-bite photos to try in the app:
  [download from Dropbox](https://www.dropbox.com/scl/fo/v46232r45a68yd3vzv0e1/AC45DWuKb6n5owM3lOgPLWU?rlkey=uce80tiqa8ejzhb1y349lkwgu&st=pam1h4a0&dl=0).

## How to run the code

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

Your browser opens http://localhost:8501. Upload a photo of an egg bite on a scale and
select **Check Egg Bite**. The app crops to the egg bite automatically and reads the
weight from the scale; if it can't, type the weight in grams. The **Evaluation** page in
the sidebar shows the test results. Press Control+C in the terminal to stop the app.

Run the automated tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Retraining (only with the private photos in `data/raw/egg_bites/` and the manifest in
`data/metadata/photos.csv`):

```bash
.venv/bin/python -m src.train      # trains and picks the threshold by 5-fold CV
.venv/bin/python -m src.explain    # saves similar-photo references for the "likely cause" hint
.venv/bin/python -m src.evaluate   # one run on the held-out test split
```

## GitHub repository

https://github.com/rickettlayne/platecheck-ai
