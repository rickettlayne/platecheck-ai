"""PlateCheck AI: egg-bite appearance and portion check (student proof of concept)."""

import hashlib
import os
from pathlib import Path

import streamlit as st

from src.autocrop import find_egg_bite
from src.dataset import apply_crop, model_crop, square_crop
from src.decision import NOT_READY, PASS, decide
from src.explain import CHECKS, band, likely_cause, load_references, overlay
from src.images import decode_photo
from src.photo_weight import read_weight_candidates, to_grams
from src.records import RESULTS_DIR, save_prediction
from src.ui import sidebar, verdict_badge
from src.weight_check import check_weight, load_standards

MODEL_DIR = Path(os.environ.get("PLATECHECK_MODEL_DIR", Path(__file__).parent / "models"))
RESULTS = Path(os.environ.get("PLATECHECK_RESULTS_DIR", RESULTS_DIR))


@st.cache_resource(show_spinner="Loading appearance model…")
def load_model(directory: str):
    """Load the trained model once; return (model, None) or (None, reason)."""
    try:
        from src.model import AppearanceModel
    except ImportError:
        return None, "Model not trained (training packages are not installed)"
    try:
        return AppearanceModel(Path(directory)), None
    except FileNotFoundError:
        return None, "Model not trained"
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        return None, f"Model could not be loaded: {exc}"


def read_scale(data: bytes) -> None:
    """Read the scale display in the photo and fill in the weight when it's sure.

    The scale weighs in grams, so any reading fills the weight box in grams; no
    reading asks for typing.
    """
    for key in ("candidates", "scale_weight"):
        st.session_state.pop(key, None)
    try:
        with st.spinner("Reading the scale…"):
            # Use original detail, not the resized on-screen preview.
            candidates = read_weight_candidates(decode_photo(data, preview=False))
    except ValueError:
        candidates = []
    st.session_state.candidates = candidates
    if candidates:
        value, unit = candidates[0]
        grams = to_grams(value, unit) if unit in ("oz", "kg") else value
        st.session_state.weight = st.session_state.scale_weight = grams
        st.session_state.ocr_message = (
            f"Read {grams:g} g from the scale and filled it in. "
            "Check it against the photo, and type over it if it's wrong.")
    else:
        st.session_state.ocr_message = ("Couldn't read the scale in this photo. "
                                        "Type the weight below, or select Skip weight.")


st.set_page_config(page_title="PlateCheck AI", page_icon="🍽️", layout="wide")
sidebar()
st.caption("PLATECHECK AI  /  STUDENT PROOF OF CONCEPT")
st.title("A more consistent plate.")
st.write("Snap the egg bite on the scale. PlateCheck finds the egg bite, reads the weight and checks both.")

try:
    standards = load_standards()
except (OSError, ValueError, TypeError, AttributeError) as exc:
    st.error(f"NOT READY — Weight settings need attention: {exc}")
    st.stop()

if not standards["confirmed"]:
    st.warning("Demo weight limits — these serving standards still need owner confirmation.")

model, model_error = load_model(str(MODEL_DIR))

photo_column, check_column = st.columns([1.25, 1], gap="large")
with photo_column:
    st.subheader("Your egg bite")
    source = st.radio("Photo source", ["Upload a photo", "Take a photo"], horizontal=True,
                      key="photo_source")
    if source == "Upload a photo":
        uploaded = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
    else:
        uploaded = st.camera_input("Take a photo of one egg bite")
    # A new photo clears the previous crop, weight and tare state.
    image_id = hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded else None
    new_photo = st.session_state.get("image_id") != image_id
    if new_photo:
        for key in ("weight", "candidates", "ocr_message", "tared",
                    "crop_size", "crop_x", "crop_y", "manual_crop", "scale_weight"):
            st.session_state.pop(key, None)
        st.session_state.image_id = image_id
    photo = crop = None
    if uploaded is not None:
        try:
            photo = decode_photo(uploaded.getvalue())
        except ValueError as exc:
            st.error(str(exc))
    if new_photo and photo is not None:
        # Read the scale in the same snapshot, so the weight usually fills itself in.
        read_scale(uploaded.getvalue())
    if photo is not None:
        crop = find_egg_bite(photo)
        with st.expander("Adjust the crop (only if the egg bite wasn't found)", expanded=crop is None):
            manual = st.toggle("Crop by hand", value=crop is None, key="manual_crop")
            c1, c2, c3 = st.columns(3)
            size = c1.slider("Crop size", 0.2, 1.0, 0.4, 0.05, key="crop_size", disabled=not manual)
            center_x = c2.slider("Left ↔ right", 0.0, 1.0, 0.5, 0.01, key="crop_x", disabled=not manual)
            center_y = c3.slider("Top ↔ bottom", 0.0, 1.0, 0.5, 0.01, key="crop_y", disabled=not manual)
        if manual:
            crop = square_crop(center_x, center_y, size, *photo.size)
        if crop is None:
            st.warning("Couldn't find the egg bite automatically. Crop it by hand above.")
        preview, cropped = st.columns([1.4, 1])
        preview.image(photo, caption="Your snapshot")
        cropped.image(apply_crop(photo, crop), caption="Egg bite found (what the model checks)")
    elif uploaded is None:
        with st.container(border=True):
            st.markdown("### Start with one clear photo")
            st.write("Photograph one egg bite in good lighting. Choose a JPEG or PNG up to 20 MB.")
    st.caption("Photos stay on this computer. A camera photo is saved only with a submitted check.")

with check_column:
    st.subheader("Portion check")
    a, b = st.columns(2)
    a.metric("Target", f"{standards['target_g']:g} g")
    b.metric("Weight range", f"{standards['min_g']:g}–{standards['max_g']:g} g")
    mode = st.radio("Weight entry", ["Use weight", "Skip weight"], horizontal=True,
                    key="weight_mode")
    skip_weight = mode == "Skip weight"
    if not skip_weight:
        if st.session_state.get("ocr_message"):
            st.info(st.session_state.ocr_message)
        if st.button("Read the scale again", disabled=photo is None):
            read_scale(uploaded.getvalue())
            st.rerun()
    weight = st.number_input("Net food weight (grams)", min_value=0.0,
                             value=None, step=1.0, format="%g",
                             placeholder="Type the scale reading", key="weight", disabled=skip_weight)
    tared = st.checkbox("I zeroed the scale with the empty dish before weighing.", value=True,
                        key="tared", disabled=skip_weight)
    st.caption("Filled in from the scale when it can be read. Type over it if it's wrong; "
               "enter only the food's weight, excluding the dish.")
    submitted = st.button("Check Egg Bite", key="check", type="primary", width="stretch")
    if submitted:
        errors = []
        if photo is None:
            errors.append("Upload a valid egg-bite photo.")
        if not skip_weight and not tared:
            errors.append("Confirm that the scale was zeroed with the empty dish.")
        try:
            status = "SKIPPED" if skip_weight else check_weight(weight, standards)
        except ValueError as exc:
            errors.append(str(exc))
        prediction = None
        if not errors and model is not None:
            try:
                full_photo = decode_photo(uploaded.getvalue(), preview=False)
                prediction = model.predict(full_photo, crop)
            except (ValueError, RuntimeError, OSError) as exc:
                errors.append(f"Appearance check failed; no result was recorded. ({exc})")
        if errors:
            for error in errors:
                st.error(error)
        else:
            decision = decide(
                prediction.label if prediction else None,
                prediction.acceptable_score if prediction else None,
                model.threshold if model else None, status, standards["confirmed"],
                model.metadata["positive_class"] if model else "acceptable", model_error)
            with st.container(border=True):
                st.markdown(verdict_badge(decision.status), unsafe_allow_html=True)
                heat = None
                if prediction:
                    score = prediction.acceptable_score
                    verdict = "Acceptable" if score >= model.threshold else "Needs review"
                    st.write(f"**Appearance:** {verdict} · score {score:.2f} "
                             f"(pass ≥ {model.threshold:.2f})")
                    try:
                        cropped_photo = model_crop(full_photo, crop)
                        hint = band(score, model.threshold)
                        references = load_references(MODEL_DIR)
                        cause = None
                        if references and not hint.startswith("Clearly"):
                            cause = likely_cause(model.features(cropped_photo), references)
                        st.caption(hint + (f". Likely cause: {cause.lower()}." if cause else "."))
                        heat = overlay(cropped_photo, model.review_map(cropped_photo))
                    except (ValueError, RuntimeError, OSError, KeyError):
                        pass  # The explanation is optional; the result above stands.
                else:
                    st.write(f"**Appearance:** {model_error}")
                from_scale = weight == st.session_state.get("scale_weight")
                st.write("**Weight:** Skipped" if skip_weight
                         else f"**Weight:** {status.capitalize()} · {weight:g} g")
                if heat is not None:
                    with st.expander("Why this appearance score?"):
                        left, right = st.columns([1, 1.2])
                        left.image(heat, caption="Red areas pushed the score toward review")
                        right.markdown("**The model checks for**\n" +
                                       "\n".join(f"- {item}" for item in CHECKS))
                        right.caption("The score runs from 0 to 1: how closely this egg bite "
                                      "matches the photos you approved. The likely cause comes "
                                      "from the most similar photos you flagged, so treat it "
                                      "as a hint, not a diagnosis.")
            try:
                save_prediction({
                    "image_sha256": image_id, "model_version": model.version if model else "",
                    "settings_version": standards["version"], "crop": crop,
                    "appearance_label": prediction.label if prediction else "",
                    "appearance_score": f"{prediction.acceptable_score:.4f}" if prediction else "",
                    "net_food_g": "" if skip_weight else weight, "weight_status": status,
                    "weight_source": "skipped" if skip_weight else (
                        "scale photo" if from_scale else "typed"),
                    "decision": decision.status, "reasons": decision.reasons,
                }, RESULTS, uploaded.getvalue() if source == "Take a photo" else None)
            except OSError as exc:
                st.warning(f"The result is shown but could not be saved: {exc}")
    elif model is None:
        st.info(f"Appearance: {model_error}. Add your inputs, then select Check Egg Bite.")

st.divider()
st.caption("Student proof of concept for Kitchens + Kocktails · not endorsed by or deployed in "
           "the restaurant · model metrics are on the Evaluation page.")
