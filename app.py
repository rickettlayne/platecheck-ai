"""Local PlateCheck prototype: photo preview and measured weight checks."""

import streamlit as st
import hashlib

from src.images import decode_photo
from src.photo_weight import read_weight_candidates, to_grams
from src.weight_check import check_weight, load_standards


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

photo_column, check_column = st.columns([1.25, 1], gap="large")
with photo_column:
    st.subheader("Your egg bite")
    uploaded = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
    photo = None
    if uploaded is not None:
        try:
            photo = decode_photo(uploaded.getvalue())
            st.image(photo, caption="Photo preview · appearance analysis is not available yet")
        except ValueError as exc:
            st.error(str(exc))
    else:
        with st.container(border=True):
            st.markdown("### Start with one clear photo")
            st.write("Photograph one egg bite in good lighting. Choose a JPEG or PNG up to 20 MB.")
    st.caption("Photos are processed locally and are not saved by this prototype.")

image_id = hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded else None
if st.session_state.get("image_id") != image_id:
    for key in ("weight", "candidates", "candidate", "ocr_unit", "ocr_message", "tared"):
        st.session_state.pop(key, None)
    st.session_state.image_id = image_id

with check_column:
    st.subheader("Portion check")
    a, b = st.columns(2)
    a.metric("Target", f"{standards['target_g']:g} g")
    b.metric("Weight range", f"{standards['min_g']:g}–{standards['max_g']:g} g")
    mode = st.radio("Weight entry", ["Use weight", "Skip weight"], horizontal=True)
    skip_weight = mode == "Skip weight"
    if not skip_weight:
        if st.button("Read weight from photo", disabled=photo is None):
            st.session_state.pop("candidate", None)
            st.session_state.pop("ocr_unit", None)
            st.session_state.candidates = []
            try:
                with st.spinner("Reading the visible weight…"):
                    # Use original detail, not the resized on-screen preview.
                    st.session_state.candidates = read_weight_candidates(
                        decode_photo(uploaded.getvalue(), preview=False)
                    )
                st.session_state.ocr_message = (
                    "Check the detected number and units against your scale before using them."
                    if st.session_state.candidates else
                    "No clear weight found. Enter it below, or select Skip weight."
                )
            except ValueError as exc:
                st.session_state.ocr_message = str(exc)
        if st.session_state.get("ocr_message"):
            st.info(st.session_state.ocr_message)
        candidates = st.session_state.get("candidates", [])
        if candidates:
            selected = st.selectbox("Possible reading", range(len(candidates)),
                                    format_func=lambda i: f"{candidates[i][0]:g} {candidates[i][1] or '(unit unknown)'}",
                                    key="candidate")
            value, detected_unit = candidates[selected]
            unit = st.selectbox("Confirm the scale's unit", ["g", "oz", "kg"],
                                index=None, placeholder="Select the unit shown on the scale", key="ocr_unit")
            if st.button("Confirm and use this reading", disabled=unit is None):
                st.session_state.weight = to_grams(value, unit)
        st.caption("Reads visible numbers only. If no reading is visible, enter the measured weight or skip.")
    weight = st.number_input("Net food weight (grams)", min_value=0.0,
                             value=None, step=1.0, format="%g",
                             placeholder="Enter the scale reading", key="weight", disabled=skip_weight)
    tared = st.checkbox("I zeroed the scale with the empty dish before weighing.", key="tared", disabled=skip_weight)
    st.caption("Enter only the food's weight, excluding the dish.")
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
        if errors:
            for error in errors:
                st.error(error)
        else:
            with st.container(border=True):
                st.markdown("### NOT READY")
                st.write("**Appearance:** Model not trained")
                st.write("**Weight:** SKIPPED — portion weight was not assessed." if skip_weight
                         else f"**Weight:** {status} · {weight:g} g")
                if not standards["confirmed"]:
                    st.write("Weight result uses demo limits pending owner confirmation.")
                st.caption("An overall PASS or REVIEW requires confirmed standards and a trained appearance model.")
    else:
        st.info("Appearance: Model not trained. Add your inputs, then select Check Egg Bite.")

st.divider()
st.caption("Student prototype · Photo cropping, appearance training, and result history are upcoming milestones.")
