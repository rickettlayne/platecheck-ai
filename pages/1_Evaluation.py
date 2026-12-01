"""Evaluation view: model details and held-out test metrics, kept off the main check page."""

import csv
import json
import os
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_META = Path(os.environ.get("PLATECHECK_MODEL_DIR", ROOT / "models")) / "appearance.json"
RESULTS = Path(os.environ.get("PLATECHECK_RESULTS_DIR", ROOT / "results"))

st.set_page_config(page_title="PlateCheck AI · Evaluation", page_icon="📊", layout="wide")
st.caption("PLATECHECK AI  /  EVALUATION")
st.title("How the model was tested")

if not MODEL_META.is_file():
    st.info("Model not trained. Run `python -m src.train`, then `python -m src.evaluate`.")
    st.stop()

meta = json.loads(MODEL_META.read_text())
a, b, c = st.columns(3)
a.metric("Model version", meta["model_version"].split("-head-")[-1])
b.metric("Threshold", f"{meta['threshold']:.2f}")
c.metric("Seed", meta["training"]["seed"])
st.caption(f"Threshold source: {meta['threshold_source']}. Architecture: {meta['architecture']}.")
st.markdown("**Images per split**")
st.table({split: counts for split, counts in meta["split_counts"].items()})

metrics_path = RESULTS / "evaluation/metrics.json"
if not metrics_path.is_file():
    st.info("No test results yet. Run `python -m src.evaluate` once training is final.")
    st.stop()
metrics = json.loads(metrics_path.read_text())
if metrics["model_version"] != meta["model_version"]:
    st.warning("These test results belong to an older model. Re-run the evaluation.")
x, y, z = st.columns(3)
x.metric("Test accuracy", f"{metrics['accuracy']:.0%}")
y.metric("Majority-class baseline", f"{metrics['majority_baseline']['accuracy']:.0%}")
z.metric("Test images / groups", f"{metrics['test_images']} / {metrics['test_groups']}")
st.table({label: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in values.items()}
          for label, values in metrics["per_class"].items()})
figure = RESULTS / "evaluation/confusion_matrix.png"
if figure.is_file():
    st.image(str(figure), width=420)
st.caption(metrics["note"])

predictions = RESULTS / "predictions.csv"
if predictions.is_file():
    st.subheader("Saved checks")
    with open(predictions, newline="") as handle:
        st.dataframe(list(csv.DictReader(handle)), use_container_width=True)
    st.download_button("Export saved checks (CSV)", predictions.read_bytes(),
                       "platecheck-predictions.csv", "text/csv")
