"""PlateCheck AI: egg-bite appearance and portion check (student proof of concept)."""

import hashlib
import os
from pathlib import Path

import streamlit as st

from src.dataset import apply_crop, square_crop
from src.decision import NOT_READY, PASS, decide
from src.images import decode_photo
from src.photo_weight import read_weight_candidates, to_grams
from src.records import RESULTS_DIR, save_prediction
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

    A reading with the scale's "g" unit mark fills the weight box; a reading
    without a unit waits for the user to confirm it; no reading asks for typing.
    """
    for key in ("candidates", "candidate", "ocr_unit", "scale_weight"):
        st.session_state.pop(key, None)
    try:
        with st.spinner("Reading the scale…"):
            # Use original detail, not the resized on-screen preview.
            candidates = read_weight_candidates(decode_photo(data, preview=False))
    except ValueError:
        candidates = []
    st.session_state.candidates = candidates
    if candidates and candidates[0][1] == "g":
        st.session_state.weight = st.session_state.scale_weight = candidates[0][0]
        st.session_state.ocr_message = (
            f"Read {candidates[0][0]:g} g from the scale and filled it in. "
            "Check it against the photo, and type over it if it's wrong.")
    elif candidates:
        st.session_state.ocr_message = "Found a reading on the scale. Confirm its unit below to use it."
    else:
        st.session_state.ocr_message = ("Couldn't read the scale in this photo. "
                                        "Type the weight below, or select Skip weight.")


st.set_page_config(page_title="PlateCheck AI", page_icon="🍽️", layout="wide")
st.caption("PLATECHECK AI  /  STUDENT PROOF OF CONCEPT")
st.title("A more consistent plate.")
st.write("Add a photo and a measured portion weight to check your egg bite.")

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
        for key in ("weight", "candidates", "candidate", "ocr_unit", "ocr_message", "tared",
                    "crop_size", "crop_x", "crop_y", "scale_weight"):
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
        st.markdown("**Confirm the crop** — one egg bite, without the scale display.")
        c1, c2, c3 = st.columns(3)
        size = c1.slider("Crop size", 0.2, 1.0, 1.0, 0.05, key="crop_size")
        center_x = c2.slider("Left ↔ right", 0.0, 1.0, 0.5, 0.01, key="crop_x")
        center_y = c3.slider("Top ↔ bottom", 0.0, 1.0, 0.5, 0.01, key="crop_y")
        crop = square_crop(center_x, center_y, size, *photo.size)
        preview, cropped = st.columns([1.4, 1])
        preview.image(photo, caption="Original photo")
        cropped.image(apply_crop(photo, crop), caption="What the model sees")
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
        candidates = st.session_state.get("candidates", [])
        if candidates and st.session_state.get("scale_weight") is None:
            selected = st.selectbox("Possible reading", range(len(candidates)),
                                    format_func=lambda i: f"{candidates[i][0]:g} {candidates[i][1] or '(unit unknown)'}",
                                    key="candidate")
            value, detected_unit = candidates[selected]
            unit = st.selectbox("Confirm the scale's unit", ["g", "oz", "kg"],
                                index=None, placeholder="Select the unit shown on the scale", key="ocr_unit")
            if st.button("Confirm and use this reading", disabled=unit is None):
                st.session_state.weight = to_grams(value, unit)
                st.session_state.scale_weight = st.session_state.weight
        if st.button("Read the scale again", disabled=photo is None):
            read_scale(uploaded.getvalue())
            st.rerun()
    weight = st.number_input("Net food weight (grams)", min_value=0.0,
                             value=None, step=1.0, format="%g",
                             placeholder="Type the scale reading", key="weight", disabled=skip_weight)
    tared = st.checkbox("I zeroed the scale with the empty dish before weighing.", key="tared", disabled=skip_weight)
    st.caption("Filled in from the scale when it can be read. Type over it if it's wrong; "
               "enter only the food's weight, excluding the dish.")
    submitted = st.button("Check Egg Bite", key="check", type="primary", use_container_width=True)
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
                prediction = model.predict(decode_photo(uploaded.getvalue(), preview=False), crop)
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
            colour = {PASS: "green", NOT_READY: "gray"}.get(decision.status, "red")
            with st.container(border=True):
                st.markdown(f"### :{colour}[{decision.status}]")
                if prediction:
                    st.write(f"**Appearance:** {prediction.label.replace('_', ' ')} · "
                             f"acceptable score {prediction.acceptable_score:.2f} "
                             f"(threshold {model.threshold:.2f})")
                else:
                    st.write(f"**Appearance:** {model_error}")
                from_scale = weight == st.session_state.get("scale_weight")
                st.write("**Weight:** SKIPPED — portion weight was not assessed." if skip_weight
                         else f"**Weight:** {status} · {weight:g} g "
                              f"({'read from the scale' if from_scale else 'typed'})")
                for reason in decision.reasons:
                    st.write(f"- {reason}")
                st.caption("Scores are model confidence, not guaranteed correctness. "
                           "Photos cannot show internal doneness, taste or food safety.")
            try:
                record = save_prediction({
                    "image_sha256": image_id, "model_version": model.version if model else "",
                    "settings_version": standards["version"], "crop": crop,
                    "appearance_label": prediction.label if prediction else "",
                    "appearance_score": f"{prediction.acceptable_score:.4f}" if prediction else "",
                    "net_food_g": "" if skip_weight else weight, "weight_status": status,
                    "weight_source": "skipped" if skip_weight else (
                        "scale photo" if from_scale else "typed"),
                    "decision": decision.status, "reasons": decision.reasons,
                }, RESULTS, uploaded.getvalue() if source == "Take a photo" else None)
                st.caption(f"Saved as check {record['run_id']} in results/predictions.csv.")
            except OSError as exc:
                st.warning(f"The result is shown but could not be saved: {exc}")
    elif model is None:
        st.info(f"Appearance: {model_error}. Add your inputs, then select Check Egg Bite.")

st.divider()
st.caption("Student proof of concept for Kitchens + Kocktails · not endorsed by or deployed in "
           "the restaurant · model metrics are on the Evaluation page.")
