# PlateCheck AI: Egg-Bite Appearance and Portion Verification

**Project Specification / AI Context Anchor**  
**Version:** 1.1 | **Updated:** November 18, 2026

This portable design reference is adapted from the November 9 specification and the design chat “Develop plating vision presentation.” The original chat and source files remain unchanged. Read this document before starting development on either computer. It is a design baseline, not evidence of an implemented or validated system.

## 1. Project Overview & Context

**First trained model — December 1, 2026 (superseded by the second model below):** Held-out test
accuracy 70% on 10 photos (majority baseline 60%); review recall 1.00, acceptable
recall 0.25 at the validation-chosen threshold 0.739; 5-fold cross-validation AUC 0.84.
Trained with Python 3.13.7 (3.11 is not installed on the owner's Mac);
`requirements-train-lock.txt` records that environment.

**Owner appearance standard — December 1, 2026:** Cheese on top that is partially
melted is acceptable. Missing cheese, or cheese less than about 30% melted, is
`appearance_review`. Recorded in `config/appearance-standards.json`. Scale displays
on this scale read in whole grams (the owner confirmed that what looked like 4.7
means 47 g: the lit mark under the digits is the scale's "g" unit marker, not a
decimal point). Twelve owner-supplied photos of egg bites without cheese
(egg_042–egg_053) were added as `appearance_review`; the combined manifest is
`config/photos_v3.csv`. With the owner's approval, photos 001, 010, 012, 014, 020,
023–026, 030–033, 035 and 036 were relabeled `appearance_review` (mostly unmelted
shredded cheese) and 019 `acceptable` (melted cheese); each change is noted in the
manifest. Result: 22 acceptable, 31 review.

**Scope update — December 1, 2026 (weight from the photo):** At the owner's
request, reading the weight from the scale in the same snapshot is now a core
feature, not experimental. The photo is taken with the egg bite on the scale; the app
reads the display (`src/scale_display.py`: blue-glow region, four rotations, majority
vote over brightness masks, requires the "g" mark) and fills in the weight. Typing
stays as the fallback; readings are always treated as grams (owner request after testing). Saved checks
record `weight_source` (scale photo, typed, skipped). On the 48 photos with a recorded
weight: 46 correct, 0 wrong, 2 unread (after fixing egg_038, where a cool shadow was
mistaken for the display).

**Automatic crop and second model — December 1, 2026 (owner testing):** Manual crop
sliders defeated the purpose of a quick snapshot, and the first model (trained on tight
crops) scored whole photos low. `src/autocrop.py` now finds the egg bite and every path
crops through `model_crop()`. Retrained on train + val with a 5-fold CV threshold (0.382)
and ±30% brightness: test accuracy 80% (4/4 good pass, 4/6 defects caught), CV AUC 0.91.
See `docs/RESULTS.md`.

**Owner settings after testing — December 1, 2026:** appearance pass mark set to 0.30
(`pass_threshold` in `config/appearance-standards.json`, overriding the trained 0.382) and
weight range widened to 55–75 g. At 0.30: test 70% (4/4 good pass, 3/6 defects caught);
CV 19/22 good pass, 23/31 defects caught. Result card wording simplified; disclaimer and
saved-check lines removed from the card (checks are still saved).

**UI update — December 1, 2026 (owner testing):** Tare box checked by default; large
check / X / ! badge for PASS / REVIEW / NOT READY; sidebar shows "Check an egg bite" and
"Model evaluation" with icons; the Evaluation page draws a themed confusion matrix in
plain-English class names instead of a white matplotlib image. This
replaces the earlier anti-goal "automatic scale-display reading".

**Implementation update — December 1, 2026:** Added the appearance pipeline:
batch-grouped splits that also join shared samples and identical images
(`src/dataset.py`), frozen ResNet-18 training with class-weighted cross-entropy and
a validation-chosen threshold (ties go to the stricter value; `src/train.py`),
held-out evaluation with per-class metrics, confusion matrix and majority baseline
(`src/evaluate.py`), the PASS/REVIEW/NOT READY rule (`src/decision.py`), local
result records (`src/records.py`), a square crop step, camera snapshots, and an
Evaluation page. Training packages are in `requirements-train.txt` so the app still
runs without PyTorch. A skipped weight gives REVIEW, never PASS. No model has been
trained on real photos yet; no accuracy is claimed. The "Current Status" paragraph
below is historical.

**Confirmed weight correction — November 24, 2026:** The owner confirmed target
60 g, minimum 55 g, maximum 70 g (inclusive; raised to 75 g on Dec 1, see below). Active weight settings are now
confirmed. Historical recorded weights were a factor of ten too small: 5.1 and
7.3 represent 51 and 73 g. The local CSV and corrected workbook use whole grams;
missing weights stay missing. Original appearance labels and notes are preserved.
This supersedes earlier pending/demo weight standards, but appearance standards
and model training remain incomplete.

The latest owner update raises the maximum to 70 g and supplies `photos_v2.csv`
as the authoritative manifest. Import these weights directly, without multiplying
again. Version: `owner-confirmed-2026-11-24-v2`. The 55 g and 70 g endpoints pass
the weight check; skipping weight is still unassessed.

**Scope update — November 24, 2026:** At the owner's request, the prototype now
offers local Mac Vision OCR for visible scale readings, with explicit number/unit
confirmation, manual entry fallback, and a skip-weight option. This supersedes
the original exclusion of scale-display reading for this experimental feature.
Skipping weight reports SKIPPED, never a passing portion. Photo changes clear
previous weight/tare state. OCR is not validated on the owner's photo collection.

**Implementation update — November 24, 2026:** The local Streamlit prototype now
implements JPEG/PNG preview, net-weight input, tare confirmation, and demo weight
checks. Overall results remain NOT READY because no appearance model is trained.
Demo limits are in `config/weight-standards.json` and are not owner-confirmed.
Cropping, camera capture, training, evaluation, and saved results remain future work.
The environment uses Python 3.11.14, Streamlit 1.50.0, and Pillow 11.3.0;
`requirements-lock.txt` records the installed dependencies. Only the UI packages
are installed for this milestone (NumPy 2.4.6 is a resolved transitive dependency,
not the earlier training baseline). Training dependencies need separate validation.
Historical status descriptions below describe the original design baseline.

**The Problem:** Inconsistent portions and visible presentation defects can increase food costs and reduce meal consistency. Kitchen staff need a quick way to compare a finished item with a defined appearance and weight standard.

**The Solution:** Build a local proof of concept that classifies an egg bite's visible appearance using deep learning, independently checks its measured food weight, and displays PASS or REVIEW with reasons. This continues my Kitchens + Kocktails special-topic concept and may support a demonstration to restaurant leadership; it is not a deployed restaurant system.

**Target Audience/User:** Initially, the student developer and instructor; subsequently, restaurant staff and leadership evaluating the concept. A user uploads or captures a photo, confirms a food-focused crop, checks the scale reading the app fills in from the same photo (or types it), and selects **Check Egg Bite**.

**Current Status:** The earlier design workspace recorded a review of 29 photographs. Those photographs and their inventory are not included in this repository. The owner plans to clean up, label, and resend the full image collection. Reconcile that new collection before training rather than assuming the earlier inventory is current. This repository currently contains setup and design documentation only; no application or trained appearance model is included. Serving standards, weight limits, physical sample/batch identities, and final labels remain pending.

## 2. The Technology Stack

**Core Language and Environment:** Python 3.11 in a dedicated `.venv`; VS Code with Codex assistance; Git for version control. Record the exact Python patch version during setup.

**Frameworks & Libraries — Selected Baseline:**

| Component | Version | Purpose |
|---|---|---|
| PyTorch / torchvision | 2.8.0 / 0.23.0 | Transfer learning and image transformations |
| Streamlit | 1.50.0 | Browser interface, image upload, camera snapshots |
| NumPy / pandas | 2.2.6 / 2.3.3 | Numerical processing and CSV records |
| Pillow | 11.3.0 | Image decoding, orientation, cropping |
| scikit-learn / Matplotlib | 1.7.2 / 3.10.7 | Evaluation metrics and figures |
| pytest | 8.4.2 | Input, decision-rule, and data-split checks |

These are historical proposed pins from the November 9 specification, not an installed/tested environment or a claim about current releases. Confirm installation on the project computer, place direct pins in `requirements.txt`, and save resolved dependencies in `requirements-lock.txt`. Document necessary version changes here. The [torchvision compatibility table](https://github.com/pytorch/vision#installation) pairs PyTorch 2.8 with torchvision 0.23 and supports Python 3.11; [Streamlit 1.50.0](https://pypi.org/project/streamlit/1.50.0/) also supports this Python version.

**Model:** ImageNet-pretrained ResNet-18 (`IMAGENET1K_V1`), with a frozen feature extractor and a new two-class head: `acceptable` or `appearance_review`. Train the head with cross-entropy; derive scores with softmax. This follows [PyTorch's transfer-learning approach](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html). Weight checking is ordinary software logic, not a learned fusion model.

**Hardware/Deployment:** Run locally on the student's Mac, initially on CPU. Use phone photographs or an available webcam, the existing digital scale, read from the photo with manual entry as backup. Internet is needed for initial package/model downloads; trained inference should run locally afterward.

## 3. Core Features & MVP (Minimum Viable Product)

**Phase 1 (The MVP):**

1. Confirm appearance standards, including whether shredded and melted cheese are both acceptable. Label examples with the owner; gather independent acceptable and visibly defective samples under comparable lighting. Dark sausage spots alone must not imply burning.
2. Record sample/batch IDs and partition data by cooking batch where possible, always keeping the same physical sample together. Reserve validation and final test groups before augmentation; if independent groups are insufficient, collect more data before claiming generalization.
3. Orient images correctly, use a user-confirmed square food crop excluding the scale display, resize to 224 × 224 RGB, and apply the pretrained model's normalization consistently. Apply modest rotation/brightness augmentation only during training.
4. Train and save the classifier, class mapping, preprocessing settings, and model version. Select the operating score threshold on validation data and freeze it before final testing. Scores are not guaranteed correctness probabilities.
5. Build the upload/camera-snapshot workflow and manual net-weight entry. PASS requires an acceptable prediction above the configured threshold and `min_g <= food_g <= max_g`; otherwise show REVIEW with reasons. Missing required configuration or model produces NOT READY, never PASS.
6. Save results locally. Report held-out accuracy, per-class precision/recall/F1, confusion matrix, class/sample counts, and comparison with a majority-class baseline. Evaluate weight rules separately. Record a demonstration using new samples and disclose errors and small-test-set limitations.

**Completion Criteria:** The trained model runs end to end; weight boundaries and missing-input cases pass checks; test groups do not overlap training; results can be exported; and setup/inference can be reproduced from the documented environment. No accuracy result is claimed before evaluation.

**Phase 2 (Enhancements):** Only after the MVP is tested and committed to Git: improve camera capture, optionally fine-tune upper model layers, expand food categories, and investigate automatic scale integration if the hardware supports it. Each model change requires validation and a fresh untouched test set if prior test results influenced development.

**Out of Scope (Anti-Goals):** Continuous video inference, POS integration, learned multimodal fusion, supply-chain forecasting, cloud hosting, authentication, and production restaurant deployment. Do not infer hidden ingredients, recipe quantities, allergens, internal doneness, nutrition, taste, or food safety from photographs.

## 4. Data Architecture & State Management

**Inputs:** Original JPEG/PNG photos or webcam snapshots; owner-provided appearance labels; a user-confirmed crop containing one egg bite; finite positive net food weight in grams; and versioned acceptance settings. Empty/multi-item scenes require recapture; automatic presence detection is outside the MVP. Convert unsupported phone formats before import. Confirm the empty dish was tared; do not treat unverified display readings as net food weights.

**Outputs:** Appearance label/score, weight status, PASS/REVIEW/NOT READY decision and reasons, local prediction records, saved model artifacts, and evaluation figures/metrics.

**Storage and Schemas:** Use local CSV/JSON files; no database server. Preserve original images in `data/raw/egg_bites/`; store derived crops separately in `data/processed/`. When the newly labeled collection arrives, reconcile it with any available earlier inventory; do not overwrite or invent missing records. The paths below describe planned files and do not imply they already exist here.

| Structure | Required fields |
|---|---|
| `data/metadata/photos.csv` | `filename`, `sha256`, `sample_id`, `batch_id`, `appearance_label`, `measured_food_g`, `split`, `notes`; retain existing image metadata |
| `data/metadata/crops.json` | Image hash → normalized `left`, `top`, `width`, `height`; coordinates in [0,1], contained within image |
| `docs/recipe-and-standards.json` | Owner-provided recipe reference if needed; target/minimum/maximum grams; acceptable appearance; tare confirmation; settings version; score threshold |
| `models/` checkpoint + metadata | State dictionary, class mapping, preprocessing, threshold, seed, data-manifest hash, environment and model versions |
| `results/predictions.csv` | `run_id`, `timestamp`, `image_sha256`, `model_version`, `settings_version`, crop, appearance label/score, net grams, weight status, decision, reasons |

**State Rules:** Unknown labels/standards remain null or blank; never fabricate them. Keep the model cached and pending form inputs in Streamlit session state. Changing the image, crop, weight, settings, or model invalidates the displayed result. Persist one complete record per explicit check; keep predictions separate from owner-confirmed labels. Save only the camera image associated with a submitted check.

## 5. AI System Rules & Aesthetics (The "Vibe")

**Code Style:** Read this specification before generating code. Use readable PEP 8 Python, type hints, and function docstrings. Separate `app.py` from `src/` modules for data preparation, training, inference, evaluation, and decision rules. Keep thresholds in configuration; use relative project paths. Set random seeds and record splits. Add dependencies or scope only with a documented reason. Preserve original photos and read-only project sources; exclude raw photos, model binaries, and generated results from Git by default.

**Error Handling:** Validate image decoding, crop bounds, units, finite positive weights, ordered weight limits, and model/configuration compatibility. Display actionable messages and log timestamped details locally. A failed inference must never reuse an old result or create a successful prediction record. Separate operational errors from an appearance or weight REVIEW. An absent model must display **Model not trained**; never substitute simulated predictions.

**UI/UX Aesthetics:** Continue the established clean Kitchens + Kocktails presentation theme: charcoal background, warm gold accents, readable ivory text, generous spacing, and restrained typography. Place the image beside clearly labeled appearance and weight results; provide one prominent action button. Pair green PASS and red REVIEW with text and reasons; use neutral NOT READY and an uncertainty explanation when appropriate. Keep technical training details on a separate evaluation view. Identify the application as a student proof of concept and avoid claims of restaurant endorsement.

**Pending Owner Decisions:** Confirm acceptable serving appearance, including cheese state; target/minimum/maximum food weight and tare procedure; physical sample/batch grouping; and the final project deadline. Until confirmed, leave affected settings unset and block decisions that depend on them. Additional photos extend the inventory without silently changing acceptance standards.

## Laptop handoff — November 18, 2026

- Project name: **PlateCheck AI**. Earlier material may call it **Smart Plate**.
- Private repository: https://github.com/rickettlayne/platecheck-ai
- The next data step is the owner’s cleaned and labeled image collection. Do not assume photos attached to an earlier chat are present on the laptop.
- First development milestone: review the supplied labels and standards, then build the upload/camera and manual-weight workflow. If the model is unavailable, show NOT READY / Model not trained.
- No training, accuracy, acceptance threshold, or operational restaurant integration has been established. Proposed technology choices require environment validation before use.
- The broader concept is order-aware meal verification using a camera and scale, including substitutions, portion consistency, and eventual cost/supply planning. Those extensions remain outside the egg-bite MVP.
- Before working on another computer, pull the latest commit. Read README.md and this document, inspect actual files, and continue from their recorded state. Commit and push intentional changes before switching computers.
- This document carries design context across computers; it does not synchronize the original chat transcripts or image attachments.
